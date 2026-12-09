import { describe, it, expect, beforeEach, afterEach } from "vitest";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { dumps } from "../utils/yaml-codec.mjs";
import { learnMetaClawProject } from "../metaclaw/project-learning.js";

async function makeTempDir(): Promise<string> {
  return await fs.mkdtemp(path.join(os.tmpdir(), "metaclaw-proj-"));
}

async function makeValidProject(root: string): Promise<void> {
  const codePath = path.join(root, "Code");
  const skillsPath = path.join(codePath, "skills");
  await fs.mkdir(path.join(codePath, "src", "modules"), { recursive: true });
  await fs.mkdir(skillsPath, { recursive: true });

  // app.py
  await fs.writeFile(path.join(codePath, "app.py"), 'from flask import Flask\napp = Flask(__name__)\n');
  // modeler.py
  await fs.writeFile(path.join(codePath, "modeler.py"), "class HFSSModeler: pass\n");
  // pyaedt_integration.py
  await fs.writeFile(
    path.join(codePath, "src", "modules", "pyaedt_integration.py"),
    "PYAEDT_AVAILABLE = False\n",
  );
  // A skill
  await fs.writeFile(
    path.join(skillsPath, "millimirror.yaml"),
    dumps({
      catalog_schema_version: "metaclaw.runtime-skill-profile/1.0",
      key: "millimirror",
      label: "MilliMirror",
      engine: "hfss",
      defaults: { frequency_ghz: 60.0 },
      status: "production",
      implemented: true,
      ui_enabled: true,
    }),
  );
  // A catalogued skill
  await fs.writeFile(
    path.join(skillsPath, "rflens.yaml"),
    dumps({
      catalog_schema_version: "metaclaw.runtime-skill-profile/1.0",
      key: "rflens",
      label: "RF Lens",
      engine: "hfss",
      defaults: {},
      status: "catalogued",
      implemented: false,
      ui_enabled: true,
    }),
  );
}

async function makeLocalSimulationProject(root: string): Promise<void> {
  const simPath = path.join(root, "python", "simulation");
  const skillsPath = path.join(simPath, "skills");
  await fs.mkdir(path.join(simPath, "modules"), { recursive: true });
  await fs.mkdir(skillsPath, { recursive: true });

  await fs.writeFile(path.join(simPath, "app.py"), 'from flask import Flask\napp = Flask(__name__)\n');
  await fs.writeFile(path.join(simPath, "modeler.py"), "class HFSSModeler: pass\n");
  await fs.writeFile(
    path.join(simPath, "modules", "pyaedt_integration.py"),
    "PYAEDT_AVAILABLE = False\n",
  );
  await fs.writeFile(
    path.join(skillsPath, "millimirror.yaml"),
    dumps({
      catalog_schema_version: "metaclaw.runtime-skill-profile/1.0",
      key: "millimirror",
      label: "MilliMirror",
      engine: "hfss",
      defaults: { frequency_ghz: 60.0 },
      status: "production",
      implemented: true,
      ui_enabled: true,
    }),
  );
}

describe("learnMetaClawProject", () => {
  let tmpDir: string;

  beforeEach(async () => {
    tmpDir = await makeTempDir();
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it("detects capabilities and skills from a valid project", async () => {
    await makeValidProject(tmpDir);
    const learned = await learnMetaClawProject(tmpDir);

    expect(learned.rootPath).toBe(path.resolve(tmpDir));
    expect(learned.capabilities).toContain("flask");
    expect(learned.capabilities).toContain("hfss");
    expect(learned.capabilities).toContain("pyaedt");
    expect(learned.capabilities).toContain("skills");
    expect(learned.availableSkillKeys).toContain("millimirror");
    expect(learned.availableSkillKeys).toContain("rflens");
    expect(learned.implementedSkillKeys).toContain("millimirror");
    expect(learned.implementedSkillKeys).not.toContain("rflens");
  });

  it("suggests simulate commands for implemented skills only", async () => {
    await makeValidProject(tmpDir);
    const learned = await learnMetaClawProject(tmpDir);

    const simulateCmds = learned.suggestedCommands.filter((c) => c.startsWith("simulate"));
    expect(simulateCmds).toContain("simulate millimirror");
    // rflens is not implemented, should not appear in simulate suggestions
    expect(simulateCmds).not.toContain("simulate rflens");
  });

  it("only suggests fabricate/model commands for HFSS-backed skills", async () => {
    await makeValidProject(tmpDir);
    await fs.writeFile(
      path.join(tmpDir, "Code", "skills", "metabioliq_60ghz.yaml"),
      dumps({
        catalog_schema_version: "metaclaw.runtime-skill-profile/1.0",
        key: "metabioliq_60ghz",
        label: "MetaBioliQ 60 GHz",
        engine: "tmm",
        defaults: {},
        status: "production",
        implemented: true,
        ui_enabled: true,
      }),
    );

    const learned = await learnMetaClawProject(tmpDir);

    expect(learned.suggestedCommands).toContain("simulate metabioliq_60ghz");
    expect(learned.suggestedCommands).not.toContain("fabricate metabioliq_60ghz");
    expect(learned.suggestedCommands).not.toContain("model metabioliq_60ghz");
  });

  it("throws a clear error when app.py is missing", async () => {
    // No Code/app.py
    await expect(learnMetaClawProject(tmpDir)).rejects.toThrow("MetaClaw Flask app not found");
  });

  it("includes key files in the result", async () => {
    await makeValidProject(tmpDir);
    const learned = await learnMetaClawProject(tmpDir);
    expect(learned.keyFiles).toContain("Code/app.py");
    expect(learned.keyFiles).toContain("Code/modeler.py");
  });

  it("prefers the self-contained python/simulation layout when present", async () => {
    await makeValidProject(tmpDir);
    await makeLocalSimulationProject(tmpDir);

    const learned = await learnMetaClawProject(tmpDir);

    expect(learned.appScriptPath).toBe(path.join(tmpDir, "python", "simulation", "app.py"));
    expect(learned.skillsPath).toBe(path.join(tmpDir, "python", "simulation", "skills"));
    expect(learned.pythonSimulationPath).toBe(path.join(tmpDir, "python", "simulation"));
    expect(learned.capabilities).toContain("local-simulation");
    expect(learned.keyFiles).toContain("python/simulation/app.py");
    expect(learned.keyFiles).toContain("python/simulation/modeler.py");
    expect(learned.keyFiles).toContain("python/simulation/modules/pyaedt_integration.py");
    expect(learned.keyFiles).toContain("python/simulation/skills/");
    expect(learned.availableSkillKeys).toContain("millimirror");
  });
});
