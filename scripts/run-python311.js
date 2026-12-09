/** Run a command with a verified CPython 3.11 interpreter. */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const requested = process.argv.slice(2);
if (requested.length === 0) {
  console.error("Usage: node scripts/run-python311.js <python arguments...>");
  process.exit(2);
}

const candidates = [];
const candidateKeys = new Set();
const addCandidate = (command, prefix, label) => {
  const key = `${command}\0${prefix.join("\0")}`;
  if (!candidateKeys.has(key)) {
    candidates.push({ command, prefix, label });
    candidateKeys.add(key);
  }
};

const isFile = (candidate) => {
  try {
    return fs.statSync(candidate).isFile();
  } catch {
    return false;
  }
};

const addCondaRoot = (roots, candidate) => {
  const value = candidate?.trim();
  if (!value) return;
  const resolved = path.resolve(value);
  try {
    if (fs.statSync(resolved).isDirectory()) roots.add(resolved);
  } catch {
    // Candidate discovery is best-effort; the probe below remains fail-closed.
  }
};

if (process.env.METACLAW_BUILD_PYTHON) {
  addCandidate(process.env.METACLAW_BUILD_PYTHON, [], "METACLAW_BUILD_PYTHON");
}
if (process.env.METACLAW_PYTHON) {
  addCandidate(process.env.METACLAW_PYTHON, [], "METACLAW_PYTHON");
}

const condaRoots = new Set();
const condaPrefix = process.env.CONDA_PREFIX?.trim();
if (condaPrefix) {
  const resolvedPrefix = path.resolve(condaPrefix);
  const prefixParent = path.dirname(resolvedPrefix);
  addCondaRoot(
    condaRoots,
    path.basename(prefixParent).toLowerCase() === "envs"
      ? path.dirname(prefixParent)
      : resolvedPrefix,
  );
}
if (process.platform === "win32") {
  for (const parent of [process.env.USERPROFILE, process.env.LOCALAPPDATA, process.env.ProgramData]) {
    if (!parent?.trim()) continue;
    for (const distribution of ["anaconda3", "miniconda3", "mambaforge", "miniforge3"]) {
      addCondaRoot(condaRoots, path.join(parent, distribution));
    }
  }
}

const condaEnvironment = Object.prototype.hasOwnProperty.call(process.env, "METACLAW_CONDA_ENV")
  ? process.env.METACLAW_CONDA_ENV?.trim() ?? ""
  : "metaclawsim";
if (condaEnvironment) {
  for (const root of condaRoots) {
    const candidate = process.platform === "win32"
      ? (condaEnvironment.toLowerCase() === "base"
        ? path.join(root, "python.exe")
        : path.join(root, "envs", condaEnvironment, "python.exe"))
      : (condaEnvironment.toLowerCase() === "base"
        ? path.join(root, "bin", "python")
        : path.join(root, "envs", condaEnvironment, "bin", "python"));
    if (isFile(candidate)) {
      addCandidate(candidate, [], `Conda environment ${condaEnvironment}`);
    }
  }
}
if (process.platform === "win32") {
  addCandidate("py", ["-3.11"], "Windows py launcher");
}
addCandidate("python3.11", [], "python3.11");
addCandidate(
  path.join(
    os.homedir(),
    ".cache",
    "metahawk-guard-py311",
    process.platform === "win32" ? "python.exe" : "bin/python",
  ),
  [],
  "MetaClaw CPython 3.11 cache",
);
addCandidate("python", [], "python");

const probe = "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 3)";
let selected;
const diagnostics = [];
for (const candidate of candidates) {
  const result = spawnSync(candidate.command, [...candidate.prefix, "-c", probe], {
    encoding: "utf8",
    shell: false,
    windowsHide: true,
  });
  if (result.status === 0) {
    selected = candidate;
    break;
  }
  const detail = result.error?.code ?? result.status ?? "unavailable";
  diagnostics.push(`${candidate.label}: ${detail}`);
}

if (!selected) {
  console.error(
    "MetaClaw requires CPython 3.11 for this build step. Set " +
      "METACLAW_PYTHON or METACLAW_BUILD_PYTHON to its executable path, " +
      "or provide the metaclawsim Conda environment. Probes: " +
      diagnostics.join(", "),
  );
  process.exit(2);
}

const completed = spawnSync(selected.command, [...selected.prefix, ...requested], {
  stdio: "inherit",
  shell: false,
  windowsHide: true,
});
if (completed.error) {
  console.error(`Could not launch ${selected.label}: ${completed.error.message}`);
  process.exit(2);
}
process.exit(completed.status ?? 2);
