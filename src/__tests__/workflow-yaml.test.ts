import fs from "node:fs/promises";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { analyzePaper } from "../metaclaw-workflow/paper-agent.js";
import { buildTmmAdvice } from "../metaclaw/simulation-advisor.js";
import { readYaml } from "../utils/yaml-file.mjs";

async function fixture(): Promise<string> {
  const root = path.resolve("tmp/yaml-migration/workflow-metadata-tests");
  await fs.mkdir(root, { recursive: true });
  return fs.mkdtemp(path.join(root, "case-"));
}

describe("owned workflow YAML boundaries", () => {
  it("reads YAML paper metadata and retained JSON without modifying either", async () => {
    const root = await fixture();
    const yaml = "title: Preserved research title\nabstract: RF unit cell at 60 GHz with copper and PLA.\n";
    const legacy = '{"title":"Preserved research title","abstract":"RF unit cell at 60 GHz with copper and PLA."}';
    for (const [name, text] of [["paper.yaml", yaml], ["old-paper.json", legacy]]) {
      const paperPath = path.join(root, name);
      await fs.writeFile(paperPath, text);
      const summary = await analyzePaper({ paperPath, availableSkills: [] });
      expect(summary.title).toBe("Preserved research title");
      expect(await fs.readFile(paperPath, "utf8")).toBe(text);
    }
  });

  it("writes numerical advice as YAML and preserves an older JSON report", async () => {
    const root = await fixture();
    const legacyPath = path.join(root, "advisor-summary.json");
    await fs.writeFile(legacyPath, '{"retained":true}');
    const advice = await buildTmmAdvice({ frequencies: [1, 2, 3], S11_dB: [-1, -4, -1] }, { outputDir: root });
    expect(advice?.metrics.best_frequency_ghz).toBe(2);
    expect(advice?.metrics.best_value_db).toBe(-4);
    expect(await readYaml(path.join(root, "advisor-summary.yaml"))).toEqual(advice);
    expect(await fs.readFile(legacyPath, "utf8")).toBe('{"retained":true}');
  });
});
