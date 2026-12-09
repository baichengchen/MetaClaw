import { describe, it, expect, vi } from "vitest";
import { AnsysAedtTranslator } from "../agents/translation/ansys-aedt-translator.js";
import { ComsolTranslator } from "../agents/translation/comsol-translator.js";
import { RemcomXfdtdTranslator } from "../agents/translation/remcom-xfdtd-translator.js";
import { TranslationRegistry } from "../agents/translation/registry.js";
import {
  buildAnsysAedtPrompt,
  buildComsolPrompt,
  buildRemcomXfdtdPrompt,
} from "../agents/translation/llm-prompts.js";
import type { LlmClient } from "../agents/shared/llm-client.js";
import type { StandardGeometry } from "../agents/translation/base.js";

function fakeLlm(reply: string): LlmClient {
  return { query: vi.fn(async () => reply) };
}

function geom(over: Partial<StandardGeometry> = {}): StandardGeometry {
  return {
    skillKey: "millimirror",
    frequencyGhz: 60,
    cellWidthMm: 2.4,
    cellHeightMm: 2.4,
    substrateEr: 3.5,
    substrateThicknessMm: 0.254,
    shape: "rectangular_patch",
    shapeParams: { patch_width: 1.2 },
    layout: { nx: 32, ny: 32, pitchMm: 2.4 },
    ...over,
  };
}

// ──────────────────────────────────────────────────────────────────────────────
// Prompt content — assert on substrings, no live calls
// ──────────────────────────────────────────────────────────────────────────────

describe("LLM prompt builders — shared conventions", () => {
  it("Ansys / COMSOL / Remcom prompts ALL pin units to mm + GHz", () => {
    for (const builder of [buildAnsysAedtPrompt, buildComsolPrompt, buildRemcomXfdtdPrompt]) {
      const p = builder(geom());
      expect(p).toMatch(/millimetres? \(mm\)/);
      expect(p).toMatch(/gigahertz \(GHz\)/);
      expect(p).toMatch(/X = column index direction/);
    }
  });

  it("Ansys prompt namechecks PyAEDT and HFSS APIs", () => {
    const p = buildAnsysAedtPrompt(geom());
    expect(p).toContain("PyAEDT");
    expect(p).toMatch(/from ansys\.aedt\.core import Hfss/);
  });

  it("COMSOL prompt namechecks the Java Application Builder API", () => {
    const p = buildComsolPrompt(geom());
    expect(p).toContain("Application Builder");
    expect(p).toMatch(/com\.comsol\.model/);
  });

  it("Remcom prompt refuses to invent an XFdtd API", () => {
    const p = buildRemcomXfdtdPrompt(geom());
    expect(p).toContain("translation unavailable");
    expect(p).toContain("Do not invent");
    expect(p).not.toContain("xfdtd_python");
  });

  it("prompt body carries every numeric field of StandardGeometry", () => {
    const p = buildAnsysAedtPrompt(
      geom({ shapeParams: { patch_width: 1.2, gap: 0.3 }, frequencyGhz: 77 }),
    );
    expect(p).toMatch(/frequency_ghz: 77/);
    expect(p).toMatch(/cell_width_mm: 2\.4/);
    expect(p).toMatch(/patch_width: 1\.2/);
    expect(p).toMatch(/gap: 0\.3/);
    expect(p).toMatch(/array_nx: 32/);
  });
});

// ──────────────────────────────────────────────────────────────────────────────
// Translator behaviour
// ──────────────────────────────────────────────────────────────────────────────

describe("Third-party translators — behaviour", () => {
  it.each([
    ["ansys_aedt", () => new AnsysAedtTranslator(fakeLlm("# PyAEDT script body"))],
    ["comsol", () => new ComsolTranslator(fakeLlm("// COMSOL Java body"))],
  ])("%s emits a script artifact carrying the LLM payload", async (target, make) => {
    const t = make();
    const out = await t.translate(geom());
    expect(out.target).toBe(target);
    expect(out.kind).toBe("script");
    expect(out.payload.length).toBeGreaterThan(0);
    expect(out.metadata.arrayCellCount).toBe(1024);
  });

  it("Remcom XFdtd fails closed without querying the LLM", async () => {
    const llm: LlmClient = { query: vi.fn(async () => "invented script") };
    const translator = new RemcomXfdtdTranslator(llm);
    const capability = translator.canHandle(geom());

    expect(capability.ok).toBe(false);
    await expect(translator.translate(geom())).rejects.toThrow(/disabled/i);
    expect(llm.query).not.toHaveBeenCalled();
  });

  it("AnsysAedt invokes the LLM exactly once per translate()", async () => {
    const llm: LlmClient = { query: vi.fn(async () => "# script") };
    const t = new AnsysAedtTranslator(llm);
    await t.translate(geom());
    expect(llm.query).toHaveBeenCalledTimes(1);
  });

  it("LLM failure yields a stub artifact + warning, not a throw", async () => {
    const broken: LlmClient = {
      query: vi.fn(async () => { throw new Error("provider offline"); }),
    };
    const out = await new AnsysAedtTranslator(broken).translate(geom());
    expect(out.kind).toBe("script");
    expect(out.metadata.warnings.length).toBeGreaterThan(0);
    expect(out.payload).toMatch(/LLM translation unavailable/);
    expect(out.payload).not.toContain("provider offline");
  });

  it.each([
    ["ansys_aedt", () => new AnsysAedtTranslator(fakeLlm("x"))],
    ["comsol", () => new ComsolTranslator(fakeLlm("x"))],
    ["remcom_xfdtd", () => new RemcomXfdtdTranslator(fakeLlm("x"))],
  ])("%s rejects non-positive frequency in canHandle", (_target, make) => {
    const out = make().canHandle(geom({ frequencyGhz: 0 }));
    expect(out.ok).toBe(false);
  });
});

// ──────────────────────────────────────────────────────────────────────────────
// Registry routing with the third-party policy
// ──────────────────────────────────────────────────────────────────────────────

describe("TranslationRegistry — third-party routing", () => {
  it("policy='third-party' picks the first registered third-party translator", async () => {
    const registry = new TranslationRegistry();
    registry.attachLlmTranslators(fakeLlm("# script"));
    const decision = await registry.route(geom(), "third-party");
    expect(decision.target).toBe("ansys_aedt");
    expect(decision.artifact.kind).toBe("script");
  });

  it("policy='third-party' falls back only to the review-only OpenEMS scaffold", async () => {
    const registry = new TranslationRegistry(); // only HFSS/TMM/OpenEMS
    const decision = await registry.route(geom({ shape: "split_ring" }), "third-party");
    expect(decision.target).toBe("openems");
    expect(decision.artifact.kind).toBe("script");
  });

  it("translateFor() targets one specific simulator by name", async () => {
    const registry = new TranslationRegistry();
    registry.attachLlmTranslators(fakeLlm("// java body"));
    const out = await registry.translateFor("comsol", geom());
    expect(out.target).toBe("comsol");
    expect(out.payload).toBe("// java body");
  });

  it("translateFor() throws on an unregistered target", async () => {
    const registry = new TranslationRegistry();
    await expect(registry.translateFor("comsol", geom())).rejects.toThrow(/No translator registered/);
  });
});
