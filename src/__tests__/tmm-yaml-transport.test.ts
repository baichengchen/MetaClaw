import { describe, expect, it } from "vitest";
import { dumps, loads } from "../utils/yaml-codec.mjs";
import { TmmYamlResultStream, TMM_YAML_RESULT_PREFIX } from "../metaclaw/tmm-yaml-transport.js";
import { tmmContractInternals } from "../metaclaw/tmm-orchestrator.js";

function frame(text: string): Buffer {
  const bytes = Buffer.from(text);
  return Buffer.concat([Buffer.from(`${TMM_YAML_RESULT_PREFIX}${bytes.length}\n`), bytes]);
}

describe("bounded TMM YAML subprocess transport", () => {
  it("retains Unicode and multiline values across every byte boundary with separate logs", () => {
    const result = { schema: "fixture", warning: "λ antenna\nsecond line", values: [3.0, -2] };
    const results: unknown[] = [], logs: string[] = [];
    const stream = new TmmYamlResultStream(value => results.push(value), line => logs.push(line));
    const bytes = Buffer.concat([Buffer.from("Iteration 1\n"), frame(dumps(result)), Buffer.from("done\n")]);
    for (const byte of bytes) stream.push(Buffer.from([byte]));
    stream.finish();
    expect(results).toEqual([result]);
    expect(logs).toEqual(["Iteration 1", "done"]);
  });

  it("rejects malformed, repeated, oversized and legacy result frames without replay", () => {
    const valid = frame("schema: fixture\n");
    for (const bytes of [Buffer.from(TMM_YAML_RESULT_PREFIX + "0\n"), Buffer.from(TMM_YAML_RESULT_PREFIX + "16777217\n"), Buffer.from('__METACLAW_TMM_RESULT__:{}\n'), frame('a: 1\na: 2\n'), frame('a: &v 1\n'), frame('[]\n'), Buffer.concat([valid, valid])]) {
      const stream = new TmmYamlResultStream(() => {}, () => {});
      expect(() => stream.push(bytes)).toThrow();
      expect(() => stream.push(valid)).toThrow(/closed/);
    }
  });

  it("rejects incomplete headers, bodies, invalid UTF-8 and missing result at EOF", () => {
    for (const bytes of [Buffer.from(TMM_YAML_RESULT_PREFIX + '20\na: 1\n'), Buffer.from(TMM_YAML_RESULT_PREFIX), Buffer.from('ordinary log\n')]) {
      const stream = new TmmYamlResultStream(() => {}, () => {});
      stream.push(bytes);
      expect(() => stream.finish()).toThrow(/truncated|without/);
    }
    const stream = new TmmYamlResultStream(() => {}, () => {});
    expect(() => stream.push(Buffer.concat([Buffer.from(TMM_YAML_RESULT_PREFIX + '1\n'), Buffer.from([0xff])]))).toThrow();
  });

  it("writes approved string overrides as YAML and retains parameter restrictions", () => {
    const encoded = tmmContractInternals.validateOverrides({ target_freq_ghz: "60", solver: "slsqp" });
    expect(encoded).toMatch(/^target_freq_ghz: /);
    expect(loads(encoded)).toEqual({ target_freq_ghz: "60", solver: "slsqp" });
    expect(() => tmmContractInternals.validateOverrides({ allow_launch: "true" })).toThrow(/Unsupported/);
    expect(() => tmmContractInternals.validateOverrides({ solver: "x\ny" })).toThrow(/printable/);
  });
});
