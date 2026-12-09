import fs from "node:fs";
import path from "node:path";
import process from "node:process";

const DEFAULT_CONDA_ENV = "metaclawsim";
const DEFAULT_PYTHON_COMMAND = "python";

/** Preserve immutable Python profiles in children as well as the -B parent. */
export function buildPythonChildEnvironment(
  baseEnvironment: NodeJS.ProcessEnv,
  overrides: NodeJS.ProcessEnv = {},
): NodeJS.ProcessEnv {
  const environment = { ...baseEnvironment, ...overrides };
  // Windows environment names are case insensitive; Node forwards one spelling.
  for (const key of Object.keys(environment)) {
    if (key.toUpperCase() === "PYTHONDONTWRITEBYTECODE") delete environment[key];
  }
  environment.PYTHONDONTWRITEBYTECODE = "1";
  return environment;
}

export type PythonRuntimeRequest = {
  condaEnv?: string;
  pythonCommand?: string;
};

export type PythonRuntimeSelection = {
  condaEnv: string;
  pythonCommand: string;
  condaExplicit: boolean;
  pythonExplicit: boolean;
};

export type CondaInvocation = {
  command: string;
  prefixArgs: string[];
};

type CondaResolutionOptions = {
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
};

function hasOwnEnvironmentValue(env: NodeJS.ProcessEnv, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(env, key);
}

function isFile(candidate: string): boolean {
  try {
    return fs.statSync(candidate).isFile();
  } catch {
    return false;
  }
}

function isDirectory(candidate: string): boolean {
  try {
    return fs.statSync(candidate).isDirectory();
  } catch {
    return false;
  }
}

/**
 * Resolve Python/Conda precedence without losing intentionally empty values.
 *
 * Any explicit Python command selects direct execution. In particular,
 * METACLAW_PYTHON is an operator override and must never be wrapped in
 * `conda run`, even when a stale METACLAW_CONDA_ENV remains in the inherited
 * environment. To select Conda, omit the Python override and configure only
 * the Conda environment. An explicitly empty Conda value remains meaningful:
 * it requests direct default Python.
 */
export function resolvePythonRuntime(
  request: PythonRuntimeRequest = {},
  env: NodeJS.ProcessEnv = process.env,
): PythonRuntimeSelection {
  const configuredPython = request.pythonCommand?.trim() ?? "";
  const environmentPython = env.METACLAW_PYTHON?.trim() ?? "";
  const pythonCommand = configuredPython || environmentPython || DEFAULT_PYTHON_COMMAND;
  const pythonExplicit = Boolean(configuredPython || environmentPython);

  const configProvidesConda = request.condaEnv !== undefined;
  const environmentProvidesConda = hasOwnEnvironmentValue(env, "METACLAW_CONDA_ENV");
  const condaExplicit = configProvidesConda || environmentProvidesConda;

  let condaEnv: string;
  if (pythonExplicit) {
    condaEnv = "";
  } else if (configProvidesConda) {
    condaEnv = request.condaEnv?.trim() ?? "";
  } else if (environmentProvidesConda) {
    condaEnv = env.METACLAW_CONDA_ENV?.trim() ?? "";
  } else {
    condaEnv = DEFAULT_CONDA_ENV;
  }

  return { condaEnv, pythonCommand, condaExplicit, pythonExplicit };
}

function condaRootFromExecutable(executable: string): string {
  const executableDir = path.dirname(path.resolve(executable));
  const directoryName = path.basename(executableDir).toLowerCase();
  if (["bin", "condabin", "scripts"].includes(directoryName)) {
    return path.dirname(executableDir);
  }
  return executableDir;
}

/** Return existing Conda installation roots in deterministic priority order. */
export function resolveCondaRoots(
  pythonCommand: string,
  options: CondaResolutionOptions = {},
): string[] {
  const env = options.env ?? process.env;
  const roots = new Set<string>();
  const addRoot = (candidate: string | null | undefined): void => {
    const value = candidate?.trim();
    if (!value) return;
    const resolved = path.resolve(value);
    if (isDirectory(resolved)) roots.add(resolved);
  };

  const condaExe = env.CONDA_EXE?.trim();
  if (condaExe) {
    addRoot(condaRootFromExecutable(condaExe));
  }

  const condaPrefix = env.CONDA_PREFIX?.trim();
  if (condaPrefix) {
    const resolvedPrefix = path.resolve(condaPrefix);
    const prefixParent = path.dirname(resolvedPrefix);
    addRoot(path.basename(prefixParent).toLowerCase() === "envs"
      ? path.dirname(prefixParent)
      : resolvedPrefix);
  }

  const explicitPython = pythonCommand.trim();
  if (explicitPython && /[\\/]/.test(explicitPython) && isFile(explicitPython)) {
    const pythonDir = path.dirname(path.resolve(explicitPython));
    const parent = path.dirname(pythonDir);
    addRoot(path.basename(parent).toLowerCase() === "envs"
      ? path.dirname(parent)
      : pythonDir);
  }

  const platform = options.platform ?? process.platform;
  if (platform === "win32") {
    const candidateParents = [env.USERPROFILE, env.LOCALAPPDATA, env.ProgramData]
      .map((entry) => entry?.trim())
      .filter((entry): entry is string => Boolean(entry));
    for (const parent of candidateParents) {
      for (const distribution of ["anaconda3", "miniconda3", "mambaforge", "miniforge3"]) {
        addRoot(path.join(parent, distribution));
      }
    }
  }

  return [...roots];
}

/**
 * Resolve a shell-free Conda command.
 *
 * Windows batch shims are deliberately never returned: child_process with
 * shell:false cannot execute them reliably and enabling a shell would turn
 * runtime configuration into a command-injection boundary.
 */
export function resolveCondaInvocation(
  pythonCommand: string,
  options: CondaResolutionOptions = {},
): CondaInvocation {
  const env = options.env ?? process.env;
  const platform = options.platform ?? process.platform;
  const configuredConda = env.CONDA_EXE?.trim();

  if (platform !== "win32") {
    if (configuredConda && isFile(configuredConda)) {
      return { command: configuredConda, prefixArgs: [] };
    }
    for (const root of resolveCondaRoots(pythonCommand, { env, platform })) {
      const candidate = path.join(root, "bin", "conda");
      if (isFile(candidate)) return { command: candidate, prefixArgs: [] };
    }
    return { command: "conda", prefixArgs: [] };
  }

  if (
    configuredConda &&
    path.extname(configuredConda).toLowerCase() === ".exe" &&
    isFile(configuredConda)
  ) {
    return { command: configuredConda, prefixArgs: [] };
  }

  const roots = resolveCondaRoots(pythonCommand, { env, platform });
  for (const root of roots) {
    for (const candidate of [
      path.join(root, "Scripts", "conda.exe"),
      path.join(root, "condabin", "conda.exe"),
    ]) {
      if (isFile(candidate)) return { command: candidate, prefixArgs: [] };
    }
  }

  for (const root of roots) {
    const basePython = path.join(root, "python.exe");
    if (isFile(basePython)) {
      return { command: basePython, prefixArgs: ["-m", "conda"] };
    }
  }

  // A bare .exe name remains shell-free and fails clearly when Conda is not on
  // PATH. Never fall back to `conda.bat` or shell:true.
  return { command: "conda.exe", prefixArgs: [] };
}

export function resolveCondaEnvironmentPython(
  condaEnv: string,
  pythonCommand: string,
  options: CondaResolutionOptions = {},
): string | null {
  const envName = condaEnv.trim();
  if (!envName) return null;

  const platform = options.platform ?? process.platform;
  for (const root of resolveCondaRoots(pythonCommand, { ...options, platform })) {
    const candidate = platform === "win32"
      ? (envName.toLowerCase() === "base"
        ? path.join(root, "python.exe")
        : path.join(root, "envs", envName, "python.exe"))
      : (envName.toLowerCase() === "base"
        ? path.join(root, "bin", "python")
        : path.join(root, "envs", envName, "bin", "python"));
    if (isFile(candidate)) return candidate;
  }

  return null;
}
