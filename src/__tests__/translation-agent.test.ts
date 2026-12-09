import { describe, it, expect } from "vitest";
import { HfssTranslator } from "../agents/translation/hfss-translator.js";
import { TmmTranslator } from "../agents/translation/tmm-translator.js";
import { OpenEmsTranslator } from "../agents/translation/openems-translator.js";
import { TranslationRegistry } from "../agents/translation/registry.js";
import type { StandardGeometry } from "../agents/translation/base.js";

function uniform32Geometry(overrides: Partial<StandardGeometry> = {}): StandardGeometry {
  return {
    skillKey: "millimirror",
    frequencyGhz: 60,
    cellWidthMm: 2.5,
    cellHeightMm: 2.5,
    substrateEr: 3.5,
    substrateThicknessMm: 0.254,
    shape: "rectangular_patch",
    shapeParams: { patch_width: 1.2, patch_length: 1.2 },
    layout: { nx: 32, ny: 32 },
    ...overrides,
  };
}

describe("HfssTranslator", () => {
  const t = new HfssTranslator();

  it("refuses the retired one-line StandardGeometry route", () => {
    const geometry = uniform32Geometry();
    const result = t.canHandle(geometry);
    expect(result.ok).toBe(false);
    expect(result.reason).toContain("canonical HFSS project contract");
    expect(() => t.translate(geometry)).toThrow(/HFSS SimIR/i);
  });
});

describe("TmmTranslator", () => {
  const t = new TmmTranslator();

  it("rejects StandardGeometry because it has no explicit layer stack", () => {
    const g = uniform32Geometry({ layout: { nx: 1, ny: 1 } });
    const result = t.canHandle(g);
    expect(result.ok).toBe(false);
    expect(result.reason).toContain("config-bound TMM skill");
    expect(() => t.translate(g)).toThrow(/disabled/i);
  });

  it("rejects shapes outside its scope", () => {
    const g = uniform32Geometry({ shape: "split_ring" });
    const res = t.canHandle(g);
    expect(res.ok).toBe(false);
  });
});

describe("OpenEmsTranslator", () => {
  const t = new OpenEmsTranslator();

  it("emits a script artifact with mm unit preamble", () => {
    const out = t.translate(uniform32Geometry());
    expect(out.kind).toBe("script");
    expect(out.payload).toContain("unit = 1e-3");
    expect(out.payload).toContain("nx = 32");
  });
});

describe("TranslationRegistry routing", () => {
  const registry = new TranslationRegistry();

  it("does not infer a TMM stack from a rectangular StandardGeometry", async () => {
    const decision = await registry.route(
      uniform32Geometry({ layout: { nx: 1, ny: 1 } }),
      "cheapest",
    );
    expect(decision.target).toBe("openems");
    expect(decision.artifact.kind).toBe("script");
  });

  it("routes a non-stratified legacy DTO only to the non-dispatchable OpenEMS scaffold", async () => {
    const decision = await registry.route(
      uniform32Geometry({ shape: "split_ring" }),
      "cheapest",
    );
    expect(decision.target).toBe("openems");
  });

  it("skips the retired HFSS legacy route under highest-fidelity policy", async () => {
    const decision = await registry.route(
      uniform32Geometry({ layout: { nx: 1, ny: 1 } }),
      "highest-fidelity",
    );
    expect(decision.target).toBe("openems");
    expect(decision.artifact.kind).toBe("script");
  });

  it("does not reinterpret explicit routing as the cheapest policy", async () => {
    await expect(registry.route(uniform32Geometry(), "explicit"))
      .rejects.toThrow(/requires translateFor/);
  });

  it("fails closed on non-finite values and canonical-key collisions", async () => {
    await expect(
      registry.route(
        uniform32Geometry({
          frequencyGhz: Number.NaN,
          shapeParams: { frequency_ghz: 77 },
        }),
      ),
    ).rejects.toThrow(/finite number|collides with a canonical simulation parameter/);
  });

  it("rejects misaligned per-cell maps instead of truncating or reindexing them", async () => {
    await expect(
      registry.translateFor(
        "hfss",
        uniform32Geometry({
          layout: { nx: 2, ny: 2, perCell: [0, 90, 180], perCellField: "phase_deg" },
        }),
      ),
    ).rejects.toThrow(/length must equal nx \* ny/);
  });

  it("routes array geometry away from TMM rather than silently reducing it", async () => {
    const decision = await registry.route(uniform32Geometry(), "cheapest");
    expect(decision.target).toBe("openems");
  });

  it("refuses output and solver settings an executable translator cannot preserve", async () => {
    await expect(
      registry.translateFor(
        "hfss",
        uniform32Geometry({
          requestedOutputs: ["near_field_e"],
          solverHints: { meshDensity: "fine" },
        }),
      ),
    ).rejects.toThrow(/cannot produce: near_field_e|cannot apply it to the solver/);
  });

  it("refuses to infer a canonical HFSS project even from named materials", async () => {
    await expect(
      registry.translateFor(
        "hfss",
        uniform32Geometry({
          materials: {
            substrate: {
              name: "Rogers RT duroid 5880",
              relativePermittivity: 3.5,
              lossTangent: 0.0009,
            },
            conductor: { name: "copper" },
          },
          requestedOutputs: ["s_parameters"],
        }),
      ),
    ).rejects.toThrow(/canonical HFSS project contract/i);
  });
});
