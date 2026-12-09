import fs from "node:fs/promises";
import path from "node:path";
import { loadSkillsFromDisk, type MetaClawSkillDef } from "./skill-loader.js";

export type LearnedMetaClawProject = {
  rootPath: string;
  codePath: string;
  skillsPath: string;
  appScriptPath: string;
  pythonSimulationPath: string | null;
  fileCount: number;
  keyFiles: string[];
  capabilities: string[];
  availableSkillKeys: string[];
  implementedSkillKeys: string[];
  suggestedCommands: string[];
};

type ProjectLayout = {
  simulationRoot: string;
  appScriptPath: string;
  skillsPath: string;
  modelerPath: string;
  pyaedtPath: string;
  pythonSimulationPath: string | null;
  keyPrefix: string;
  capabilities: string[];
  label: "local-simulation" | "legacy-code";
};

async function fileExists(filePath: string): Promise<boolean> {
  try {
    await fs.access(filePath);
    return true;
  } catch {
    return false;
  }
}

async function countFilesShallow(dir: string): Promise<number> {
  try {
    const entries = await fs.readdir(dir, { withFileTypes: true });
    let count = 0;
    for (const entry of entries) {
      if (entry.isFile()) count++;
      if (entry.isDirectory() && !entry.name.startsWith(".") && entry.name !== "node_modules") {
        try {
          const sub = await fs.readdir(path.join(dir, entry.name));
          count += sub.length;
        } catch {
          // ignore unreadable subdirectory
        }
      }
    }
    return count;
  } catch {
    return 0;
  }
}

async function resolveProjectLayout(rootPath: string): Promise<ProjectLayout> {
  const localSimulationRoot = path.join(rootPath, "python", "simulation");
  const localApp = path.join(localSimulationRoot, "app.py");

  if (await fileExists(localApp)) {
    return {
      simulationRoot: localSimulationRoot,
      appScriptPath: localApp,
      skillsPath: path.join(localSimulationRoot, "skills"),
      modelerPath: path.join(localSimulationRoot, "modeler.py"),
      pyaedtPath: path.join(localSimulationRoot, "modules", "pyaedt_integration.py"),
      pythonSimulationPath: localSimulationRoot,
      keyPrefix: "python/simulation",
      capabilities: ["local-simulation"],
      label: "local-simulation",
    };
  }

  const legacyCodeRoot = path.join(rootPath, "Code");
  const legacyApp = path.join(legacyCodeRoot, "app.py");
  if (await fileExists(legacyApp)) {
    return {
      simulationRoot: legacyCodeRoot,
      appScriptPath: legacyApp,
      skillsPath: path.join(legacyCodeRoot, "skills"),
      modelerPath: path.join(legacyCodeRoot, "modeler.py"),
      pyaedtPath: path.join(legacyCodeRoot, "src", "modules", "pyaedt_integration.py"),
      pythonSimulationPath: null,
      keyPrefix: "Code",
      capabilities: [],
      label: "legacy-code",
    };
  }

  // Fallback: check METACLAW_INSTALL_DIR env var (standalone mode)
  const installDir = process.env.METACLAW_INSTALL_DIR;
  if (installDir) {
    const installSimRoot = path.join(installDir, "python", "simulation");
    const installApp = path.join(installSimRoot, "app.py");
    if (await fileExists(installApp)) {
      return {
        simulationRoot: installSimRoot,
        appScriptPath: installApp,
        skillsPath: path.join(installSimRoot, "skills"),
        modelerPath: path.join(installSimRoot, "modeler.py"),
        pyaedtPath: path.join(installSimRoot, "modules", "pyaedt_integration.py"),
        pythonSimulationPath: installSimRoot,
        keyPrefix: "python/simulation",
        capabilities: ["local-simulation"],
        label: "local-simulation",
      };
    }
  }

  // Return null to signal nothing found.
  return null as unknown as ProjectLayout;
}

export async function learnMetaClawProject(
  rootPath: string,
): Promise<LearnedMetaClawProject> {
  const resolved = path.resolve(rootPath);
  const layout = await resolveProjectLayout(resolved);

  if (!layout) {
    throw new Error(
      `MetaClaw Flask app not found in ${resolved}. Expected python/simulation/app.py or the legacy Code/app.py layout.`,
    );
  }

  const capabilities: string[] = ["flask", ...layout.capabilities, "conda-ansys"];
  const keyFiles: string[] = [`${layout.keyPrefix}/app.py`];

  if (await fileExists(layout.modelerPath)) {
    capabilities.push("hfss");
    keyFiles.push(`${layout.keyPrefix}/modeler.py`);
  }

  if (await fileExists(layout.pyaedtPath)) {
    capabilities.push("pyaedt");
    keyFiles.push(
      layout.label === "local-simulation"
        ? `${layout.keyPrefix}/modules/pyaedt_integration.py`
        : `${layout.keyPrefix}/src/modules/pyaedt_integration.py`,
    );
  }

  if (await fileExists(layout.skillsPath)) {
    capabilities.push("skills");
    keyFiles.push(`${layout.keyPrefix}/skills/`);
  }

  const tmmRunnerPath = path.join(resolved, "python", "tmm", "runner.py");
  if (await fileExists(tmmRunnerPath)) {
    capabilities.push("tmm");
    keyFiles.push("python/tmm/runner.py");
  }

  const allSkills: MetaClawSkillDef[] = await loadSkillsFromDisk(layout.skillsPath);
  const availableSkillKeys = allSkills.map((skill) => skill.key);
  const implementedSkills = allSkills.filter((skill) => skill.implemented !== false);
  const implementedSkillKeys = implementedSkills.map((skill) => skill.key);

  const fileCount = await countFilesShallow(resolved);
  const suggestedCommands = [
    ...implementedSkills.map((skill) => `simulate ${skill.key}`),
    ...implementedSkills
      .filter((skill) => skill.engine === "hfss")
      .map((skill) => `fabricate ${skill.key}`),
    ...implementedSkills
      .filter((skill) => skill.engine === "hfss")
      .map((skill) => `model ${skill.key}`),
    "paper reproduce <path>",
    "list skills",
    "status",
    "help",
  ];

  return {
    rootPath: resolved,
    codePath: layout.simulationRoot,
    skillsPath: layout.skillsPath,
    appScriptPath: layout.appScriptPath,
    pythonSimulationPath: layout.pythonSimulationPath,
    fileCount,
    keyFiles,
    capabilities,
    availableSkillKeys,
    implementedSkillKeys,
    suggestedCommands,
  };
}
