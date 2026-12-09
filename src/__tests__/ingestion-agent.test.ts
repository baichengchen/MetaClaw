import { describe, it, expect, vi } from "vitest";
import { dumps } from "../utils/yaml-codec.mjs";
import { IngestionAgent } from "../agents/ingestion/sweep-extractor.js";
import { expandSweep } from "../agents/ingestion/sweep-expander.js";
import {
  MAX_SWEEP_COMBINATIONS,
  type SweepDescriptor,
} from "../agents/ingestion/types.js";
import type { LlmClient } from "../agents/shared/llm-client.js";

// All tests use a FakeLlmClient — no live API calls.
function fakeLlm(reply: string): LlmClient {
  return { query: vi.fn(async () => reply) };
}

const MOCK_PAPER = {
  title: "MilliMirror: 60–70 GHz Reflective Metasurface",
  abstract: "We present a 32x32 metasurface for mm-wave reflection.",
  body: "We swept frequency from 60 to 70 GHz at 11 points; cell width was 2.0, 2.2, 2.4 mm.",
};

const VALID_LLM_REPLY = dumps({
  summary: "32x32 mm-wave reflector",
  axes: [
    {
      kind: "frequency",
      name: "frequency_ghz",
      unit: "GHz",
      values: [60, 62, 64, 66, 68, 70],
    },
    {
      kind: "geometry",
      name: "cell_width",
      unit: "mm",
      values: [2.0, 2.2, 2.4],
    },
    {
      kind: "polarization",
      name: "polarization",
      values: ["TE", "TM"],
    },
  ],
});

describe("IngestionAgent — extraction", () => {
  it("requests YAML and parses a well-formed reply into ParameterAxis records", async () => {
    const model = fakeLlm(VALID_LLM_REPLY);
    const agent = new IngestionAgent(model);
    const sweep = await agent.extractFromText(MOCK_PAPER);
    expect(vi.mocked(model.query).mock.calls[0][0]).toContain("Return ONLY one YAML mapping");
    expect(sweep.descriptor.axes).toHaveLength(3);
    expect(sweep.descriptor.axes[0].name).toBe("frequency_ghz");
    expect(sweep.descriptor.axes[0].values).toEqual([60, 62, 64, 66, 68, 70]);
    expect(sweep.combinations.length).toBe(6 * 3 * 2);  // 36
    expect(sweep.truncated).toBe(false);
  });

  it("emits an empty sweep on un-parseable LLM replies (no throws)", async () => {
    const agent = new IngestionAgent(fakeLlm("totally unparseable response"));
    const sweep = await agent.extractFromText(MOCK_PAPER);
    expect(sweep.combinations).toHaveLength(0);
    expect(sweep.descriptor.axes).toHaveLength(0);
  });

  it("survives an LLM that throws", async () => {
    const agent = new IngestionAgent({
      query: vi.fn(async () => { throw new Error("provider down"); }),
    });
    const sweep = await agent.extractFromText(MOCK_PAPER);
    expect(sweep.combinations).toHaveLength(0);
  });

  it("rejects axes whose kind is not in the allowed list", async () => {
    const reply = JSON.stringify({
      axes: [
        { kind: "temperature", name: "temp_k", values: [300] },
        { kind: "frequency", name: "f", values: [60] },
      ],
    });
    const agent = new IngestionAgent(fakeLlm(reply));
    const sweep = await agent.extractFromText(MOCK_PAPER);
    expect(sweep.descriptor.axes).toHaveLength(1);
    expect(sweep.descriptor.axes[0].name).toBe("f");
  });

  it("rejects polarization values outside the canonical set", async () => {
    const reply = JSON.stringify({
      axes: [
        { kind: "polarization", name: "polarization", values: ["TE", "wibble", "RCP"] },
      ],
    });
    const agent = new IngestionAgent(fakeLlm(reply));
    const sweep = await agent.extractFromText(MOCK_PAPER);
    expect(sweep.descriptor.axes[0].values).toEqual(["TE", "RCP"]);
  });

  it("coerces numeric strings on numeric axes and dedupes", async () => {
    const reply = JSON.stringify({
      axes: [
        { kind: "frequency", name: "f", values: [60, "62", 60, "garbage", 64] },
      ],
    });
    const agent = new IngestionAgent(fakeLlm(reply));
    const sweep = await agent.extractFromText(MOCK_PAPER);
    expect(sweep.descriptor.axes[0].values).toEqual([60, 62, 64]);
  });

  it("drops axes with empty value arrays", async () => {
    const reply = JSON.stringify({
      axes: [
        { kind: "frequency", name: "f", values: [] },
        { kind: "geometry", name: "cell_width", values: [1.0] },
      ],
    });
    const agent = new IngestionAgent(fakeLlm(reply));
    const sweep = await agent.extractFromText(MOCK_PAPER);
    expect(sweep.descriptor.axes).toHaveLength(1);
  });
});

describe("expandSweep — combinatorial cap", () => {
  it("caps combinations at MAX_SWEEP_COMBINATIONS", () => {
    // 10 × 10 × 10 = 1000, way over the 50 cap
    const desc: SweepDescriptor = {
      paperTitle: "test",
      axes: [
        { kind: "frequency", name: "f", values: Array.from({ length: 10 }, (_, i) => 60 + i) },
        { kind: "geometry",  name: "w", values: Array.from({ length: 10 }, (_, i) => 1 + i * 0.1) },
        { kind: "geometry",  name: "h", values: Array.from({ length: 10 }, (_, i) => 1 + i * 0.1) },
      ],
    };
    const out = expandSweep(desc);
    expect(out.combinations.length).toBe(MAX_SWEEP_COMBINATIONS);
    expect(out.totalCombinationCount).toBe(1000);
    expect(out.truncated).toBe(true);
    expect(out.truncationStrategy).toBe("stratified");
  });

  it("does not truncate when total ≤ cap", () => {
    const desc: SweepDescriptor = {
      paperTitle: "test",
      axes: [
        { kind: "frequency", name: "f", values: [60, 70] },
        { kind: "geometry", name: "w", values: [1, 2, 3] },
      ],
    };
    const out = expandSweep(desc);
    expect(out.combinations).toHaveLength(6);
    expect(out.truncated).toBe(false);
  });

  it("stratified truncation includes the first and last combinations", () => {
    const desc: SweepDescriptor = {
      paperTitle: "test",
      axes: [
        { kind: "frequency", name: "f", values: Array.from({ length: 200 }, (_, i) => i) },
      ],
    };
    const out = expandSweep(desc, { strategy: "stratified" });
    expect(out.combinations[0].f).toBe(0);
    expect(out.combinations[out.combinations.length - 1].f).toBe(199);
  });

  it("head truncation takes a contiguous prefix", () => {
    const desc: SweepDescriptor = {
      paperTitle: "test",
      axes: [
        { kind: "frequency", name: "f", values: Array.from({ length: 200 }, (_, i) => i) },
      ],
    };
    const out = expandSweep(desc, { strategy: "head" });
    expect(out.combinations[0].f).toBe(0);
    expect(out.combinations[out.combinations.length - 1].f).toBe(MAX_SWEEP_COMBINATIONS - 1);
  });

  it("custom cap is honoured", () => {
    const desc: SweepDescriptor = {
      paperTitle: "test",
      axes: [
        { kind: "frequency", name: "f", values: Array.from({ length: 100 }, (_, i) => i) },
      ],
    };
    const out = expandSweep(desc, { cap: 7 });
    expect(out.combinations).toHaveLength(7);
    expect(out.truncated).toBe(true);
  });

  it("returns 0 combinations when no axes survive filtering", () => {
    const out = expandSweep({ paperTitle: "x", axes: [] });
    expect(out.combinations).toHaveLength(0);
    expect(out.truncated).toBe(false);
  });
});
