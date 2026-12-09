import { describe, expect, it } from "vitest";
import {
  extractJsonFromLlmReply,
  extractYamlFromLlmReply,
  MAX_AGENT_LLM_REPLY_CHARS,
  toNumericRecord,
} from "../agents/shared/json-utils.js";

describe("strict agent JSON utilities", () => {
  it("parses exactly one YAML mapping and one optional enclosing fence", () => {
    const source = 'summary: "铜 antenna"\naxes:\n  - kind: frequency\n    values: [60, 62]\n';
    expect(extractYamlFromLlmReply(source)).toEqual({ summary: "铜 antenna", axes: [{ kind: "frequency", values: [60, 62] }] });
    expect(extractYamlFromLlmReply(`\`\`\`yaml\n${source}\`\`\``)).toEqual(extractYamlFromLlmReply(source));
    expect(extractYamlFromLlmReply('Here is the answer\nvalue: 1')).toBeNull();
    expect(extractYamlFromLlmReply('value: 1\n---\nvalue: 2')).toBeNull();
  });

  it("rejects duplicate, unsafe, ambiguous and unbounded YAML replies without repair", () => {
    for (const text of ['value: 1\nvalue: 2', '__proto__: {polluted: true}', 'value: &ref 3', 'value: .nan', 'value: 9007199254740993', `value: "${"x".repeat(8193)}"`]) expect(extractYamlFromLlmReply(text)).toBeNull();
  });
  it("extracts the first complete object without greedily merging later text", () => {
    expect(extractJsonFromLlmReply('prefix {"value":1} suffix {"value":2}')).toEqual({ value: 1 });
  });

  it("rejects oversized, prototype-bearing, and excessively nested replies", () => {
    expect(extractJsonFromLlmReply(`{"x":"${"x".repeat(MAX_AGENT_LLM_REPLY_CHARS)}"}`)).toBeNull();
    expect(extractJsonFromLlmReply('{"__proto__":{"polluted":true}}')).toBeNull();
    expect(extractJsonFromLlmReply(`${"{".repeat(20)}"x":1${"}".repeat(20)}`)).toBeNull();
  });

  it("accepts only finite JSON numbers under safe parameter names", () => {
    const raw = JSON.parse(
      '{"frequency_ghz":60,"numeric_string":"61","unsafe-key":2,"constructor":3}',
    ) as Record<string, unknown>;
    expect(toNumericRecord(raw)).toEqual({ frequency_ghz: 60 });
  });
});
