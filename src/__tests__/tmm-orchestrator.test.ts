import { createHash } from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { tmmContractInternals } from "../metaclaw/tmm-orchestrator.js";

const sha256 = (value: string): string => createHash("sha256").update(value).digest("hex");

describe("TMM result contract", () => {
  let root: string;
  let configPath: string;
  let resultsRoot: string;
  let outputDir: string;
  let artifactPath: string;

  beforeEach(async () => {
    const tmpRoot = path.resolve(process.cwd(), "tmp");
    await fs.mkdir(tmpRoot, { recursive: true });
    root = await fs.mkdtemp(path.join(tmpRoot, "tmm-contract-"));
    configPath = path.join(root, "config.json");
    resultsRoot = path.join(root, "python", "tmm", "results");
    outputDir = path.join(resultsRoot, "run-1");
    artifactPath = path.join(outputDir, "trace.npy");
    await fs.mkdir(outputDir, { recursive: true });
    await fs.writeFile(configPath, "{}\n", "utf8");
    await fs.writeFile(artifactPath, "trace-evidence\n", "utf8");
  });

  afterEach(async () => {
    await fs.rm(root, { recursive: true, force: true });
  });

  async function validPayload(): Promise<Record<string, unknown>> {
    const configText = await fs.readFile(configPath, "utf8");
    const artifactText = await fs.readFile(artifactPath, "utf8");
    return {
      schema: "metaclaw.tmm-result/1.0",
      success: true,
      engine: "tmm",
      stage: "scientific_success",
      executionMode: "reduced_order_transfer_matrix",
      operationCompleted: true,
      scientificSuccess: true,
      solverExecutionVerified: true,
      resultSemanticsVerified: true,
      optimizerConverged: true,
      outcomeContract: {
        schema: "metaclaw.simulation-outcome/v1",
        phase: "terminal",
        status: "scientific_success",
        terminal: true,
        operation_completed: true,
        scientific_success: true,
      },
      scientificScope: "1-D stratified transfer-matrix model; not 3-D full-wave.",
      configPath,
      configSha256: sha256(configText),
      outputDir,
      artifacts: [
        {
          name: path.basename(artifactPath),
          path: artifactPath,
          size_bytes: Buffer.byteLength(artifactText),
          sha256: sha256(artifactText),
        },
      ],
      plotData: {
        frequencies: [59, 60, 61],
        S11_dB: [-3, -10, -4],
        S21_dB: [-1, -2, -1],
        S12_dB: [-1, -2, -1],
        S22_dB: [-3, -9, -4],
      },
      targetFrequencyGHz: 60,
      layerResults: [
        {
          name: "layer",
          is_fixed: false,
          material_fill_fraction: 0.3,
          infill: 0.3,
          thickness_mm: 1.0,
        },
      ],
    };
  }

  it("accepts a hash-bound, finite, converged reduced-order result", async () => {
    const result = await tmmContractInternals.validateRunnerPayload(
      await validPayload(),
      configPath,
      resultsRoot,
    );
    expect(result.scientificSuccess).toBe(true);
    expect(result.outcomeContract.scientific_success).toBe(true);
  });

  it("rejects success without convergence and verification", async () => {
    const payload = await validPayload();
    payload.optimizerConverged = false;
    await expect(
      tmmContractInternals.validateRunnerPayload(payload, configPath, resultsRoot),
    ).rejects.toThrow(/lacks convergence/i);
  });

  it("rejects incomplete traces and non-finite samples", async () => {
    const incomplete = await validPayload();
    (incomplete.plotData as Record<string, unknown>).S11_dB = [-3, -10];
    await expect(
      tmmContractInternals.validateRunnerPayload(incomplete, configPath, resultsRoot),
    ).rejects.toThrow(/length/i);

    const nonFinite = await validPayload();
    (nonFinite.plotData as Record<string, unknown>).S11_dB = [-3, Number.NaN, -4];
    await expect(
      tmmContractInternals.validateRunnerPayload(nonFinite, configPath, resultsRoot),
    ).rejects.toThrow(/finite/i);
  });

  it("rejects an escaped output directory or tampered artifact", async () => {
    const escaped = await validPayload();
    escaped.outputDir = root;
    await expect(
      tmmContractInternals.validateRunnerPayload(escaped, configPath, resultsRoot),
    ).rejects.toThrow(/escaped/i);

    const tampered = await validPayload();
    await fs.writeFile(artifactPath, "changed\n", "utf8");
    await expect(
      tmmContractInternals.validateRunnerPayload(tampered, configPath, resultsRoot),
    ).rejects.toThrow(/metadata|hash/i);
  });

  it("rejects unknown or control-character overrides before process spawn", () => {
    expect(() => tmmContractInternals.validateOverrides({ geometry: "box" })).toThrow(
      /unsupported/i,
    );
    expect(() =>
      tmmContractInternals.validateOverrides({ target_freq_ghz: "60\nmalformed" }),
    ).toThrow(/printable/i);
  });

  it("rejects unknown result fields and contradictory material-fill aliases", async () => {
    const unknown = await validPayload();
    unknown.unreviewedClaim = true;
    await expect(
      tmmContractInternals.validateRunnerPayload(unknown, configPath, resultsRoot),
    ).rejects.toThrow(/unsupported fields/i);

    const contradictory = await validPayload();
    const layer = (contradictory.layerResults as Array<Record<string, unknown>>)[0]!;
    layer.infill = 0.8;
    await expect(
      tmmContractInternals.validateRunnerPayload(contradictory, configPath, resultsRoot),
    ).rejects.toThrow(/contradictory material fill/i);
  });

  it("rejects nonmonotonic frequency evidence", async () => {
    const payload = await validPayload();
    (payload.plotData as Record<string, unknown>).frequencies = [59, 61, 60];
    await expect(
      tmmContractInternals.validateRunnerPayload(payload, configPath, resultsRoot),
    ).rejects.toThrow(/strictly increasing/i);
  });

  it("rejects a target frequency outside the evidence trace", async () => {
    const payload = await validPayload();
    payload.targetFrequencyGHz = 77;
    await expect(
      tmmContractInternals.validateRunnerPayload(payload, configPath, resultsRoot),
    ).rejects.toThrow(/within the positive frequency evidence trace/i);
  });

  it("requires verified semantics even for a nonconverged evidence-only candidate", async () => {
    const payload = await validPayload();
    payload.success = false;
    payload.stage = "nonconverged_candidate_retained";
    payload.scientificSuccess = false;
    payload.optimizerConverged = false;
    payload.resultSemanticsVerified = false;
    payload.outcomeContract = {
      schema: "metaclaw.simulation-outcome/v1",
      phase: "terminal",
      status: "evidence_only",
      terminal: true,
      operation_completed: true,
      scientific_success: false,
      evidence_scope: "nonconverged_1d_tmm_candidate_only",
    };
    await expect(
      tmmContractInternals.validateRunnerPayload(payload, configPath, resultsRoot),
    ).rejects.toThrow(/verified evidence-only semantics/i);
  });
});
