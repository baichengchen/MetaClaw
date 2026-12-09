import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { afterEach, describe, expect, it } from "vitest";
import { extractRepositoryContracts } from "../installer/setup.js";
import { REPOSITORY_CONTRACT_ASSETS, REPOSITORY_CONTRACT_MANIFEST } from "../installer/repository-contract-assets.js";

const roots: string[] = [];
function fixture() {
  fs.mkdirSync("tmp", { recursive: true });
  const root = fs.mkdtempSync(path.resolve("tmp/installer-contracts-"));
  roots.push(root);
  return root;
}
afterEach(() => { for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true }); });
describe("source-free repository contract installation", () => {
  it("installs exact schema/license bytes and preserves neighboring user files", () => {
    const root = fixture();
    const neighbor = path.join(root, "skills/hfss-desktop-pyaedt/user-note.txt");
    fs.mkdirSync(path.dirname(neighbor), { recursive: true });
    fs.writeFileSync(neighbor, "preserve");
    expect(extractRepositoryContracts(root)).toBe(8);
    for (const name of ["skills/hfss-desktop-pyaedt/SKILL.md", "src/agents/ir/canonical-simulation.schema.yaml"]) {
      expect(fs.readFileSync(path.join(root, name))).toEqual(fs.readFileSync(path.resolve(name)));
    }
    for (const record of REPOSITORY_CONTRACT_MANIFEST.files) {
      const bytes = fs.readFileSync(path.join(root, record.path));
      expect(bytes.length).toBe(record.bytes);
      expect(createHash("sha256").update(bytes).digest("hex")).toBe(record.sha256);
    }
    expect(extractRepositoryContracts(root)).toBe(8);
    expect(fs.readFileSync(neighbor, "utf8")).toBe("preserve");
  });
  it("rejects missing/tampered payload before creating any contract files", () => {
    const root = fixture();
    const changed = { ...REPOSITORY_CONTRACT_ASSETS, "src/agents/ir/simir.schema.yaml": "{}" };
    expect(() => extractRepositoryContracts(root, changed)).toThrow();
    const missing = { ...REPOSITORY_CONTRACT_ASSETS };
    delete missing["src/agents/ir/simir.schema.yaml"];
    expect(() => extractRepositoryContracts(root, missing)).toThrow();
    expect(fs.readdirSync(root)).toEqual([]);
  });
  it("rejects a redirected destination before touching another directory", () => {
    const root = fixture(); const outside = fixture();
    fs.symlinkSync(outside, path.join(root, "src"), "junction");
    expect(() => extractRepositoryContracts(root)).toThrow("Linked");
    expect(fs.readdirSync(outside)).toEqual([]);
    expect(fs.existsSync(path.join(root, "skills"))).toBe(false);
  });
});
