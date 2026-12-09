/**
 * Install the GPU-matched PyTorch build into the metaclawsim development environment.
 *
 * MetaClaw development runs in the Conda environment `metaclawsim` only. A plain
 * `pip install -r python/simulation/requirements.txt` cannot pick a CUDA build:
 * PyPI's Windows torch wheels are CPU-only and requirement files cannot branch on
 * the local GPU. This command reuses the Windows installer's selection
 * (`src/installer/online/torch.ts`) and its pinned wheel catalog
 * (`torch-builds.yaml`), so the development environment receives exactly the
 * torch/torchvision pair a user's installed runtime receives on the same GPU.
 *
 * Only torch and torchvision are replaced (`--no-deps`). Every other package in
 * metaclawsim, including numpy and PyAEDT, is left untouched. The wheels are
 * downloaded and hash-checked first; the environment is changed only by a
 * local, offline install that is never interrupted by a timeout.
 *
 * Usage:
 *   npm run setup:metaclawsim-torch               install the selected build if needed
 *   npm run setup:metaclawsim-torch -- --check    report only; exit 1 when it differs
 *   npm run setup:metaclawsim-torch -- --dry-run  print the pinned requirements and pip commands
 *   options: --torch auto|cpu|cu126|cu128|cu130   --python <metaclawsim python.exe>
 */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { YamlFrameReader } from "../src/utils/yaml-frame.mjs";
import { selectTorchBuild, type TorchSelection } from "../src/installer/online/torch.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SHA256 = /^[0-9a-f]{64}$/;
const DOWNLOAD_TIMEOUT_MS = 3_600_000;

export type EnvironmentReport = {
  executable: string;
  python: string;
  torch: string | null;
  torchCuda: string | null;
  cudaAvailable: boolean;
  cudaDevices: string[];
  cudaSmoke: boolean;
  numpySmoke: boolean;
  torchvision: string | null;
  visionSmoke: boolean;
  numpy: string | null;
  numpyBlas: string | null;
  pyaedt: boolean;
  error: string | null;
};

export type CliOptions = { check: boolean; dryRun: boolean; torch: string; python: string | null };

export function parseArgs(argv: readonly string[]): CliOptions {
  const options: CliOptions = { check: false, dryRun: false, torch: "auto", python: null };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--check") options.check = true;
    else if (arg === "--dry-run") options.dryRun = true;
    else if (arg === "--torch" || arg === "--python") {
      const value = argv[++i];
      if (!value || value.startsWith("--")) throw new Error(`${arg} requires a value`);
      if (arg === "--torch") options.torch = value;
      else options.python = value;
    } else throw new Error(`Unknown argument: ${arg}`);
  }
  if (options.check && options.dryRun) throw new Error("--check and --dry-run cannot be combined");
  return options;
}

/** Owner directive 2026-09-14: MetaClaw work uses the Conda environment metaclawsim only. */
export function isMetaclawsimPython(executable: string): boolean {
  return /[\\/]envs[\\/]metaclawsim[\\/]python\.exe$/i.test(executable.trim());
}

function checkedWheels(selection: TorchSelection) {
  const pairs = [["torch", selection.version, selection.wheel], ["torchvision", selection.torchvision.version, selection.torchvision.wheel]] as const;
  for (const [name, , wheel] of pairs) {
    if (!/^https:\/\/[^\s"]+\.whl$/.test(wheel.url)) throw new Error(`${name} wheel URL is not an https wheel link`);
    if (!SHA256.test(wheel.sha256)) throw new Error(`${name} wheel hash is not a SHA-256 digest`);
  }
  return pairs;
}

/** Direct, hash-pinned wheel references used to download the selected pair. */
export function renderDevTorchRequirements(selection: TorchSelection): string {
  return `${checkedWheels(selection).map(([name, , wheel]) => `${name} @ ${wheel.url} --hash=sha256:${wheel.sha256}`).join("\n")}\n`;
}

/** Version pins with the same hashes, resolved only from the local download folder. */
export function renderOfflineTorchRequirements(selection: TorchSelection): string {
  return `${checkedWheels(selection).map(([name, version, wheel]) => `${name}==${version} --hash=sha256:${wheel.sha256}`).join("\n")}\n`;
}

export function pipDownloadArgs(requirementsPath: string, wheelDir: string): string[] {
  return ["-m", "pip", "download", "--disable-pip-version-check", "--no-input", "--no-deps", "--require-hashes",
    "--only-binary=:all:", "-d", wheelDir, "-r", requirementsPath];
}

export function pipInstallArgs(offlineRequirementsPath: string, wheelDir: string): string[] {
  return ["-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--no-deps", "--force-reinstall",
    "--require-hashes", "--only-binary=:all:", "--no-index", "--find-links", wheelDir, "--no-warn-script-location",
    "-r", offlineRequirementsPath];
}

/** Automatic GPU detection must never silently put CPU PyTorch into metaclawsim. */
export function cpuFallbackRefusal(options: CliOptions, selection: TorchSelection): string | null {
  if (options.torch !== "auto" || selection.id !== "cpu") return null;
  return `Automatic selection fell back to CPU PyTorch (${selection.reason}). Fix GPU detection, or rerun with --torch cpu to install CPU PyTorch deliberately. metaclawsim was not changed.`;
}

/** Differences between the environment and the selected build; empty means it already matches. */
export function environmentProblems(report: EnvironmentReport, selection: TorchSelection): string[] {
  const problems: string[] = [];
  if (report.error) problems.push(`probe failed: ${report.error}`);
  if (report.torch !== selection.runtimeVersion) problems.push(`torch is ${report.torch ?? "not installed"}, expected ${selection.runtimeVersion}`);
  if (report.torchvision !== selection.torchvision.runtimeVersion) {
    problems.push(`torchvision is ${report.torchvision ?? "not installed"}, expected ${selection.torchvision.runtimeVersion}`);
  }
  if (report.torch === selection.runtimeVersion && !report.numpySmoke) problems.push("torch/numpy interoperation failed");
  if (selection.cuda && report.torch === selection.runtimeVersion) {
    if (report.torchCuda !== selection.cuda) problems.push(`torch CUDA runtime is ${report.torchCuda ?? "none"}, expected ${selection.cuda}`);
    if (!report.cudaAvailable) problems.push("torch.cuda.is_available() is False");
    else if (!report.cudaSmoke) problems.push("a CUDA tensor operation failed");
    else if (report.torchvision === selection.torchvision.runtimeVersion && !report.visionSmoke) problems.push("a torchvision CUDA operation failed");
  }
  return problems;
}

/**
 * Conda's Intel MKL numpy loads its own OpenMP runtime next to the one bundled in the torch wheel,
 * and processes that use both abort (REPO-014). metaclawsim uses the pip OpenBLAS numpy instead.
 */
export function numpyBlasProblem(report: EnvironmentReport): string | null {
  return report.numpyBlas && /mkl/i.test(report.numpyBlas)
    ? `numpy ${report.numpy} is built on ${report.numpyBlas}, whose OpenMP runtime conflicts with torch's and aborts the solver lanes. Replace it with the pip OpenBLAS wheel of the same version (docs/commands/README.md, Development Python environment).`
    : null;
}

/** True when the right packages are present but the GPU runtime fails; reinstalling identical wheels cannot help. */
export function onlyRuntimeProblems(report: EnvironmentReport, selection: TorchSelection): boolean {
  return !report.error && report.torch === selection.runtimeVersion && report.torchvision === selection.torchvision.runtimeVersion
    && environmentProblems(report, selection).length > 0;
}

/** Commands that put the previous torch state back, derived from the pre-install probe. */
export function rollbackCommands(executable: string, before: EnvironmentReport): string[] {
  const quoted = `"${executable}"`;
  return [["torch", before.torch], ["torchvision", before.torchvision]].map(([name, version]) => version
    ? `${quoted} -m pip install --no-deps --force-reinstall ${name}==${version.replace(/\+.*$/, "")}`
    : `${quoted} -m pip uninstall -y ${name}`);
}

const PROBE = String.raw`
import importlib.util, runpy, sys
codec = runpy.run_path(sys.argv[1])
output_stream = sys.stdout
sys.stdout = sys.stderr
out = {"executable": sys.executable, "python": sys.version.split()[0], "torch": None, "torchCuda": None,
       "cudaAvailable": False, "cudaDevices": [], "cudaSmoke": False, "numpySmoke": False, "torchvision": None,
       "visionSmoke": False, "numpy": None, "numpyBlas": None, "pyaedt": False, "error": None}
try:
    out["pyaedt"] = importlib.util.find_spec("ansys.aedt.core") is not None
except Exception:
    out["pyaedt"] = False
numpy = None
try:
    import numpy
    out["numpy"] = numpy.__version__
    try:
        out["numpyBlas"] = str(numpy.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"])
    except Exception:
        out["numpyBlas"] = None
except Exception as exc:
    numpy = None
    out["error"] = "numpy: %s" % exc
torch = None
try:
    import torch
    out["torch"] = torch.__version__
    out["torchCuda"] = torch.version.cuda
    if numpy is not None:
        out["numpySmoke"] = float(torch.from_numpy(numpy.ones(3)).sum()) == 3.0
    out["cudaAvailable"] = bool(torch.cuda.is_available())
    if out["cudaAvailable"]:
        out["cudaDevices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        out["cudaSmoke"] = float(torch.ones(4, device="cuda").sum().item()) == 4.0
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        out["error"] = out["error"] or "torch: %s" % exc
except Exception as exc:
    out["error"] = out["error"] or "torch: %s" % exc
try:
    import torchvision
    out["torchvision"] = torchvision.__version__
    if out["cudaSmoke"]:
        from torchvision.ops import nms
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda")
        out["visionSmoke"] = int(nms(boxes, torch.tensor([1.0], device="cuda"), 0.5).numel()) == 1
except ModuleNotFoundError as exc:
    if exc.name != "torchvision":
        out["error"] = out["error"] or "torchvision: %s" % exc
except Exception as exc:
    out["error"] = out["error"] or "torchvision: %s" % exc
body = codec["dumps"]({"schema": "metaclaw.environment-probe/2", "payload": out}, max_bytes=1048576, max_depth=24).encode("utf-8")
output_stream.buffer.write(("METACLAW-YAML/1 %d\n" % len(body)).encode("ascii") + body)
output_stream.buffer.flush()
`;

function run(executable: string, args: readonly string[], timeout: number | undefined, inherit = false) {
  const result = spawnSync(executable, args, { cwd: REPO_ROOT, encoding: "utf8", timeout, windowsHide: true,
    stdio: inherit ? "inherit" : "pipe" });
  if (result.error) throw result.error;
  return result;
}

export function resolveTargetPython(explicit: string | null): string {
  let executable = explicit;
  if (!executable) {
    const result = run(process.execPath, [path.join(REPO_ROOT, "scripts", "run-python311.js"), "-c", "import sys; print(sys.executable)"], 120_000);
    if (result.status !== 0) throw new Error(`Could not resolve the repository Python: ${(result.stderr || "").trim()}`);
    executable = result.stdout.trim().split(/\r?\n/).pop() ?? "";
  }
  if (!isMetaclawsimPython(executable)) {
    throw new Error(`Refusing to modify ${executable || "an unresolved interpreter"}: MetaClaw development uses the Conda environment metaclawsim only. `
      + "Pass --python <path to envs\\metaclawsim\\python.exe>, or unset METACLAW_PYTHON and METACLAW_BUILD_PYTHON.");
  }
  if (!fs.existsSync(executable)) throw new Error(`metaclawsim Python was not found at ${executable}`);
  return executable;
}

export function parseEnvironmentProbe(stdout: string): EnvironmentReport {
  const records: unknown[] = [];
  const reader = new YamlFrameReader(value => records.push(value));
  reader.push(Buffer.from(stdout, "utf8")); reader.finish();
  const record = records[0] as { schema?: unknown; payload?: unknown } | undefined;
  if (records.length !== 1 || !record || Object.keys(record).length !== 2 || record.schema !== "metaclaw.environment-probe/2" || !record.payload || typeof record.payload !== "object" || Array.isArray(record.payload)) throw new Error("Invalid environment probe document.");
  const value = record.payload as Record<string, unknown>;
  const nullable = ["torch", "torchCuda", "torchvision", "numpy", "numpyBlas", "error"];
  const booleans = ["cudaAvailable", "cudaSmoke", "numpySmoke", "visionSmoke", "pyaedt"];
  if (Object.keys(value).length !== 14 || typeof value.executable !== "string" || typeof value.python !== "string"
      || nullable.some(key => value[key] !== null && typeof value[key] !== "string")
      || booleans.some(key => typeof value[key] !== "boolean")
      || !Array.isArray(value.cudaDevices) || value.cudaDevices.some(item => typeof item !== "string")) throw new Error("Invalid environment probe fields.");
  return value as unknown as EnvironmentReport;
}

function probe(executable: string): EnvironmentReport {
  const result = run(executable, ["-B", "-c", PROBE, path.join(REPO_ROOT, "python/metaclaw_core/yaml_io.py")], 180_000);
  try {
    if (result.status !== 0) throw new Error("Probe did not complete.");
    return parseEnvironmentProbe(result.stdout || "");
  } catch {
    throw new Error(`Environment probe failed (exit ${result.status}): ${(result.stderr || "").trim().slice(-800)}`);
  }
}

function pipCheckLines(executable: string): string[] {
  const result = run(executable, ["-m", "pip", "check", "--disable-pip-version-check"], 180_000);
  const stdout = `${result.stdout ?? ""}`;
  if (result.status !== 0 && !stdout.trim()) throw new Error(`pip check failed: ${`${result.stderr ?? ""}`.trim().slice(-800)}`);
  const lines = stdout.split(/\r?\n/).map((line) => line.trim()).filter((line) => line && !/^No broken requirements/i.test(line));
  const invalid = `${result.stderr ?? ""}`.split(/\r?\n/).map((line) => line.trim()).filter((line) => /Ignoring invalid distribution/i.test(line));
  return [...lines, ...invalid];
}

/** Other processes running this interpreter keep torch DLLs mapped, which breaks an in-place reinstall on Windows. */
function processesUsing(executable: string): string[] {
  const escaped = executable.replace(/'/g, "''");
  const command = `Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -ieq '${escaped}' } | ForEach-Object { '{0} {1}' -f $_.ProcessId, $_.CommandLine }`;
  const result = run("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", command], 60_000);
  if (result.status !== 0) throw new Error(`Could not list running metaclawsim processes: ${`${result.stderr ?? ""}`.trim().slice(-400)}`);
  return `${result.stdout ?? ""}`.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
}

function pipStashDirectories(executable: string): string[] {
  const sitePackages = path.join(path.dirname(executable), "Lib", "site-packages");
  return fs.existsSync(sitePackages) ? fs.readdirSync(sitePackages).filter((name) => name.startsWith("~")) : [];
}

function describe(report: EnvironmentReport): string {
  const gpu = report.cudaAvailable ? `CUDA ${report.torchCuda} on ${report.cudaDevices.join(", ")}` : "no CUDA device in torch";
  return `python ${report.python}; torch ${report.torch ?? "missing"}; torchvision ${report.torchvision ?? "missing"}; ${gpu}; numpy ${report.numpy ?? "missing"} (${report.numpyBlas ?? "unknown BLAS"}); PyAEDT ${report.pyaedt ? "present" : "absent"}`;
}

function timestamp(): string {
  return new Date().toISOString().replace(/[:.]/g, "-");
}

export function main(argv: readonly string[] = process.argv.slice(2)): number {
  const options = parseArgs(argv);
  const executable = resolveTargetPython(options.python);
  const selection = selectTorchBuild(options.torch);
  console.log(`metaclawsim: ${executable}`);
  console.log(`Selected build: ${selection.id} (${selection.reason})`);
  const before = probe(executable);
  console.log(`Current: ${describe(before)}`);
  const blasProblem = numpyBlasProblem(before);
  if (blasProblem) {
    console.log(`- ${blasProblem}`);
    return 1;
  }
  const problems = environmentProblems(before, selection);
  if (!problems.length) {
    console.log("metaclawsim already has the selected PyTorch build. Nothing to do.");
    return 0;
  }
  for (const problem of problems) console.log(`- ${problem}`);
  if (onlyRuntimeProblems(before, selection)) {
    console.log("The selected packages are already installed, so reinstalling them cannot fix this. Check the NVIDIA driver and GPU state.");
    return 1;
  }
  if (options.check) {
    console.log("Run `npm run setup:metaclawsim-torch` to install the selected build.");
    return 1;
  }
  const refusal = cpuFallbackRefusal(options, selection);
  if (options.dryRun) {
    if (refusal) console.log(`Note: an install would be refused. ${refusal}`);
    console.log("Download requirements:\n" + renderDevTorchRequirements(selection).trimEnd());
    console.log(`Download: "${executable}" ${pipDownloadArgs("<download requirements>", "<wheel folder>").join(" ")}`);
    console.log("Offline install requirements:\n" + renderOfflineTorchRequirements(selection).trimEnd());
    console.log(`Install: "${executable}" ${pipInstallArgs("<offline requirements>", "<wheel folder>").join(" ")}`);
    return 0;
  }
  if (refusal) throw new Error(refusal);

  const busy = processesUsing(executable);
  if (busy.length) {
    throw new Error(`metaclawsim is in use by:\n  ${busy.join("\n  ")}\nStop these processes and rerun. metaclawsim was not changed.`);
  }

  const recordDir = path.join(REPO_ROOT, "tmp", "metaclawsim-env");
  const wheelDir = path.join(recordDir, `wheels-${selection.id}`);
  fs.mkdirSync(wheelDir, { recursive: true });
  const stamp = timestamp();
  const downloadRequirements = path.join(recordDir, `torch-${selection.id}-download-${stamp}.txt`);
  const offlineRequirements = path.join(recordDir, `torch-${selection.id}-offline-${stamp}.txt`);
  fs.writeFileSync(downloadRequirements, renderDevTorchRequirements(selection));
  fs.writeFileSync(offlineRequirements, renderOfflineTorchRequirements(selection));

  console.log(`Downloading and hash-checking torch ${selection.runtimeVersion} and torchvision ${selection.torchvision.runtimeVersion} into ${path.relative(REPO_ROOT, wheelDir)} (may exceed 2 GB)...`);
  const download = run(executable, pipDownloadArgs(downloadRequirements, wheelDir), DOWNLOAD_TIMEOUT_MS, true);
  if (download.status !== 0) throw new Error(`pip download failed with exit code ${download.status}. metaclawsim was not changed.`);

  const freeze = run(executable, ["-m", "pip", "freeze", "--disable-pip-version-check"], 180_000);
  if (freeze.status !== 0) throw new Error("pip freeze failed. metaclawsim was not changed.");
  const freezePath = path.join(recordDir, `pip-freeze-before-${stamp}.txt`);
  fs.writeFileSync(freezePath, freeze.stdout);
  const conflictsBefore = new Set(pipCheckLines(executable));
  const stashBefore = new Set(pipStashDirectories(executable));
  const restore = () => {
    console.error(`The previous package list is in ${path.relative(REPO_ROOT, freezePath)}. To restore the previous torch state:`);
    for (const command of rollbackCommands(executable, before)) console.error(`  ${command}`);
  };
  console.log(`Saved the previous package list to ${path.relative(REPO_ROOT, freezePath)}`);

  const busyNow = processesUsing(executable);
  if (busyNow.length) {
    throw new Error(`A metaclawsim process started during the download:\n  ${busyNow.join("\n  ")}\nStop it and rerun. metaclawsim was not changed.`);
  }
  console.log("Installing from the verified local wheels...");
  let install;
  try {
    install = run(executable, pipInstallArgs(offlineRequirements, wheelDir), undefined, true);
  } catch (error) {
    console.error(`pip install could not run: ${error instanceof Error ? error.message : String(error)}`);
    restore();
    return 1;
  }
  if (install.status !== 0) {
    console.error(`pip install failed with exit code ${install.status}.`);
    restore();
    return 1;
  }

  let after: EnvironmentReport;
  try {
    after = probe(executable);
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    console.error("metaclawsim verification failed.");
    restore();
    return 1;
  }
  console.log(`After: ${describe(after)}`);
  const remaining = environmentProblems(after, selection);
  if (before.numpy !== after.numpy) remaining.push(`numpy changed from ${before.numpy} to ${after.numpy}`);
  if (before.pyaedt && !after.pyaedt) remaining.push("PyAEDT is no longer importable");
  for (const line of pipCheckLines(executable).filter((entry) => !conflictsBefore.has(entry))) remaining.push(`new dependency problem: ${line}`);
  for (const name of pipStashDirectories(executable).filter((entry) => !stashBefore.has(entry))) remaining.push(`pip left a partial directory in site-packages: ${name}`);
  if (remaining.length) {
    for (const problem of remaining) console.error(`- ${problem}`);
    console.error("metaclawsim verification failed.");
    restore();
    return 1;
  }
  fs.rmSync(wheelDir, { recursive: true, force: true });
  console.log("metaclawsim now has the GPU-matched PyTorch build.");
  return 0;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    process.exitCode = main();
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 2;
  }
}
