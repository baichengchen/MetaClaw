import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { afterEach, expect, it } from "vitest";
import { renderPythonAssetsModule, renderRepositoryContractAssetsModule } from "../../scripts/embed-python.js";

const roots: string[] = [];
afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

it("emits exact fixture source and YAML contracts through the shared literal writer", () => {
  fs.mkdirSync("tmp/yaml-migration", { recursive: true });
  const root = fs.mkdtempSync(path.resolve("tmp/yaml-migration/embed-fixture-"));
  roots.push(root);
  const content = "# λ, quotes: \" and ' and backslash \\\nvalue = 'line\\n'\n";
  fs.mkdirSync(path.join(root, "python"));
  fs.writeFileSync(path.join(root, "python/fixture.py"), content);
  fs.writeFileSync(path.join(root, "fixture.py"), content);
  fs.writeFileSync(path.join(root, "contract.yaml"), "schema: fixture/2\nvalue: λ\n");
  const policy = {
    schema: "fixture/2", files: ["fixture.py"], rootFiles: ["fixture.py"],
    rootDirectories: [], excludedFiles: [], excludedDirectoryNames: [],
    excludedFileNames: [], includedFiles: [], allowedExtensions: [".py"], maxFileBytes: 1024,
  };
  const contractPolicy = {
    ...policy, files: ["contract.yaml"], rootFiles: ["contract.yaml"], allowedExtensions: [".yaml"],
  };
  const source = renderPythonAssetsModule({ root, policy }) +
    renderRepositoryContractAssetsModule({ root, contractPolicy });
  // Execute only our emitted inert fixture module, never repository runtime source.
  const plain = source.replace(/export const /g, "const ")
    .replace(/: Record<string, string>/g, "").replace(/ as const;/g, ";");
  const values = vm.runInNewContext(plain +
    "\n({ PYTHON_ASSETS, PYTHON_ASSET_MANIFEST, AGENT_SKILL_ASSETS, AGENT_SKILL_ASSET_MANIFEST, REPOSITORY_CONTRACT_ASSETS, REPOSITORY_CONTRACT_MANIFEST })");
  expect(values.PYTHON_ASSETS["fixture.py"]).toBe(content);
  expect(values.AGENT_SKILL_ASSETS["fixture.py"]).toBe(content);
  expect(values.REPOSITORY_CONTRACT_ASSETS["contract.yaml"]).toBe("schema: fixture/2\nvalue: λ\n");
  for (const manifest of [values.PYTHON_ASSET_MANIFEST, values.AGENT_SKILL_ASSET_MANIFEST, values.REPOSITORY_CONTRACT_MANIFEST]) {
    expect(manifest.schema).toMatch(/\.v2$/);
    expect(manifest.policyEncoding).toBe("yaml-v2");
    expect(manifest.fileCount).toBe(1);
  }
});
