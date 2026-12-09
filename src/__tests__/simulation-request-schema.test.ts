import { describe, expect, it } from "vitest";
import {
  normalizeSimulationParam,
  normalizeSimulationParams,
} from "../metaclaw/simulation-request-schema.js";
import { SIMULATION_ENGINE_IDS } from "../metaclaw/simulation-backend-catalog.js";

describe("simulation request schema", () => {
  it.each([
    ["35 µm", "0.035"],
    ["35 μm", "0.035"],
    ["35Âµm", "0.035"],
    ["35Î¼m", "0.035"],
  ])("normalizes micro-unit spelling %s", (raw, expected) => {
    expect(normalizeSimulationParam("metal_thickness", raw)).toEqual({ ok: true, value: expected });
  });

  it("normalizes length and frequency quantities into the key's canonical unit", () => {
    expect(normalizeSimulationParam("cell_width", "2.4 cm")).toEqual({ ok: true, value: "24" });
    expect(normalizeSimulationParam("frequency_ghz", "5800 MHz")).toEqual({ ok: true, value: "5.8" });
    expect(normalizeSimulationParam("sweep_start_mhz", "5.8 GHz")).toEqual({ ok: true, value: "5800" });
    expect(normalizeSimulationParam("conductive_pla_conductivity_s_per_m", "250 S/m")).toEqual({
      ok: true,
      value: "250",
    });
  });

  it("requires units for dimensional values extracted from natural language", () => {
    const result = normalizeSimulationParam("cell_width", "2.4", { requireExplicitUnit: true });
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.issue.code).toBe("missing_unit");
  });

  it("rejects dimensionally incompatible units", () => {
    const result = normalizeSimulationParam("cell_width", "60 GHz");
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.issue.code).toBe("invalid_unit");
  });

  it("normalizes enums and rejects unknown enum values", () => {
    expect(normalizeSimulationParam("metal_material", "aluminium")).toEqual({
      ok: true,
      value: "aluminum",
    });
    expect(normalizeSimulationParam("engine", "Remcom XFdtd")).toEqual({
      ok: true,
      value: "remcom_xfdtd",
    });
    expect(normalizeSimulationParam("mesh_density", "ultra").ok).toBe(false);
  });

  it("accepts exactly the engines declared by the backend catalog", () => {
    for (const engine of SIMULATION_ENGINE_IDS) {
      expect(normalizeSimulationParam("engine", engine)).toEqual({ ok: true, value: engine });
    }
    expect(normalizeSimulationParam("engine", "unregistered_solver").ok).toBe(false);
  });

  it("keeps output semantics explicit and rejects ambiguous near-field requests", () => {
    expect(normalizeSimulationParam("requested_outputs", "E-field and H-field, far field")).toEqual({
      ok: true,
      value: "near_field_e,near_field_h,far_field",
    });
    const ambiguous = normalizeSimulationParam("requested_outputs", "near field");
    expect(ambiguous.ok).toBe(false);
    if (!ambiguous.ok) expect(ambiguous.issue.message).toMatch(/ambiguous/);
  });

  it("validates related sweep and mesh settings together", () => {
    const result = normalizeSimulationParams({
      sweep_start_ghz: "6 GHz",
      sweep_stop_ghz: "5 GHz",
      mesh_min_passes: "8",
      mesh_max_passes: "4",
    });
    expect(result.issues.map((issue) => issue.key)).toEqual([
      "sweep_stop_ghz",
      "mesh_max_passes",
    ]);
  });
});
